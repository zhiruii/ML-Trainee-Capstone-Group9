export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`skeleton ${className}`} />;
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <div className="pill pill-rose !rounded-lg !py-2 !px-3">{message}</div>
  );
}
